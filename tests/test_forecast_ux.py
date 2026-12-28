"""UX tests for freq='1', direct CSV path loading, friendly_errors, and actionable hints."""

from __future__ import annotations

from datetime import date
import errno
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import batchforecast
import batchforecast._csv as csv_mod
from batchforecast._input import InvalidDataError
from batchforecast.models import Naive, SeasonalNaive, WindowAverage
from batchforecast.pro import ForecastError, Forecaster, friendly_errors


def _write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.write_text(text, encoding=encoding, newline="")
    return path


def _daily_csv(tmp_path: Path, name: str = "sales.csv") -> Path:
    lines = ["unique_id,ds,y"]
    dates = pd.date_range("2026-11-02", periods=56, freq="D")
    for uid, base in (("S01", 30), ("S02", 20)):
        for i, dt in enumerate(dates):
            lines.append(f"{uid},{dt.strftime('%Y-%m-%d')},{base + (i % 7)}")
    return _write(tmp_path / name, "\n".join(lines) + "\n")


def _int_df() -> pd.DataFrame:
    return pd.DataFrame({
        "unique_id": ["A", "B"] * 6,
        "ds": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
        "y": [2, 1, 8, 2, 2, 3, 8, 4, 2, 5, 8, 6],
    })


def test_freq_string_one_matches_int_one_across_entries():
    df = _int_df()
    models = {"last": Naive(), "cycle": SeasonalNaive(2)}

    fc1 = Forecaster(models=models, freq=1)
    fc_str = Forecaster(models=models, freq="1")
    assert fc1.freq == 1 and fc_str.freq == 1

    pd.testing.assert_frame_equal(
        fc1.forecast(df, h=2).candidates,
        fc_str.forecast(df, h=2).candidates,
    )
    pd.testing.assert_frame_equal(
        fc1.backtest(df, h=2, windows=2).scores,
        fc_str.backtest(df, h=2, windows=2).scores,
    )
    sel_int = fc1.select(df, h=2, windows=2, expected_cutoff=6)
    sel_str = fc_str.select(df, h=2, windows=2, expected_cutoff=6)
    pd.testing.assert_frame_equal(sel_int.forecast, sel_str.forecast)
    pd.testing.assert_frame_equal(sel_int.summary, sel_str.summary)

    sess = fc_str.session(h=2, windows=2)
    pd.testing.assert_frame_equal(sess.update(df).forecast, sel_int.forecast)

    pd.testing.assert_frame_equal(
        batchforecast.forecast(df, h=1, freq="1"),
        batchforecast.forecast(df, h=1, freq=1),
    )


@pytest.mark.parametrize(
    "bad_freq",
    [" 1", "1 ", "01", "+1", "1.0", 1.0, np.float64(1.0), True, False, np.bool_(True),
     np.timedelta64(1, "ns"), 2, "2", "d", "1D", None],
)
def test_adjacent_invalid_freqs_rejected(bad_freq):
    with pytest.raises(ForecastError) as exc:
        Forecaster(models={"last": Naive()}, freq=bad_freq)
    assert exc.value.code == "invalid_option"
    assert exc.value.stage == "options"
    assert exc.value.context == {"parameter": "freq"}
    assert "not calendar dates" in str(exc.value)


def test_freq_ds_and_model_option_hints_preserve_structure(tmp_path):
    csv_path = _daily_csv(tmp_path)
    raw_df = pd.read_csv(csv_path)
    dt_df = raw_df.copy()
    dt_df["ds"] = pd.to_datetime(dt_df["ds"])
    models = {"last": Naive(), "week": SeasonalNaive(7)}

    with pytest.raises(ForecastError) as exc:
        Forecaster(models=models, freq=1).select(raw_df, h=7, windows=2)
    assert exc.value.code == "invalid_data"
    assert exc.value.stage == "input"
    assert exc.value.context == {"field": "ds"}
    assert isinstance(exc.value.__cause__, InvalidDataError)
    assert "freq='D'" in str(exc.value)

    with pytest.raises(ForecastError) as exc:
        Forecaster(models=models, freq="1").select(dt_df, h=7, windows=2)
    assert exc.value.code == "invalid_data"
    assert exc.value.context == {"field": "ds"}
    assert "freq='D'" in str(exc.value)

    for bad_val in ("2026-11-02", date(2026, 11, 2), np.datetime64("2026-11-02", "D")):
        obj_df = pd.DataFrame({"unique_id": ["A", "A"], "ds": pd.Series([1, bad_val], dtype=object), "y": [1.0, 2.0]})
        with pytest.raises(ForecastError) as exc:
            Forecaster(models={"last": Naive()}, freq=1).forecast(obj_df, h=1)
        assert exc.value.code == "invalid_data"
        assert exc.value.context == {"field": "ds", "position": 1}
        assert "'D'" in str(exc.value)

    with pytest.raises(ForecastError) as exc:
        Forecaster(models=models, freq="D").select(_int_df(), h=2, windows=1)
    assert exc.value.code == "invalid_data"
    assert exc.value.context == {"field": "ds"}
    assert "freq=1" in str(exc.value)

    with pytest.raises(ForecastError) as exc:
        Forecaster(models=models, freq="D").select(raw_df, h=7, windows=2)
    assert exc.value.code == "invalid_data"
    assert exc.value.context == {"field": "ds"}
    assert "CSV file path" in str(exc.value)

    tz_df = dt_df.copy()
    tz_df["ds"] = tz_df["ds"].dt.tz_localize("UTC")
    with pytest.raises(ForecastError) as exc:
        Forecaster(models=models, freq="D").forecast(tz_df, h=1)
    assert exc.value.code == "invalid_data"
    assert "timezone" in str(exc.value).lower()

    with pytest.raises(ForecastError) as exc:
        Forecaster(models=models, freq="D").select(dt_df, h=7, windows=1, expected_cutoff="2026-12-27")
    assert exc.value.code == "invalid_option"
    assert exc.value.context == {"parameter": "expected_cutoff"}
    assert "pd.Timestamp" in str(exc.value)

    with pytest.raises(ForecastError) as exc:
        Forecaster(models=models, freq=1).select(_int_df(), h=2, windows=1, expected_cutoff=pd.Timestamp("2026-12-27"))
    assert exc.value.code == "invalid_option"
    assert exc.value.context == {"parameter": "expected_cutoff"}
    assert "'D'" in str(exc.value)

    fc_bare = Forecaster(models=[Naive()], freq="D")
    assert list(fc_bare.models) == ["Naive"]
    with pytest.raises(ForecastError) as exc:
        Forecaster(models=[Naive(), Naive()], freq="D")
    assert exc.value.code == "invalid_option" and "alias" in str(exc.value).lower()
    with pytest.raises(ForecastError) as exc:
        Forecaster(models={"last": Naive}, freq="D")
    assert exc.value.code == "invalid_option" and "instantiate" in str(exc.value)


def test_direct_csv_valid_formats_bom_tilde_reordered_and_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    content = (
        "\ufeffy,ds,unique_id\r\n"
        "10,2026-11-02,001\r\n"
        "11.5,2026-11-03T00:00:00,001\r\n"
        "12,2026-11-04 00:00:00.000000000,001\r\n"
        "-0.0,2026-11-02,NA\r\n"
        "1e2,2026-11-03,null\r\n"
        "9007199254740992,2026-11-04,\"A,B\"\r\n"
        "-0,2026-11-04,None\r\n"
    )
    _write(tmp_path / "data.csv", content)
    df_tilde = csv_mod.read_csv_table("~/data.csv", freq="D")
    df_path = csv_mod.read_csv_table(tmp_path / "data.csv", freq="D")
    pd.testing.assert_frame_equal(df_tilde, df_path)
    assert list(df_path.columns) == ["unique_id", "ds", "y"]
    assert df_path["unique_id"].tolist() == ["001", "001", "001", "NA", "null", "A,B", "None"]
    assert not df_path["unique_id"].isna().any()
    assert str(df_path["ds"].dtype) == "datetime64[us]"
    assert np.signbit(df_path["y"].iloc[3])
    assert np.signbit(df_path["y"].iloc[6])
    assert df_path["y"].iloc[4] == 100.0
    assert df_path["y"].iloc[5] == 9007199254740992.0

    # Integer freq='1' CSV passed directly to Forecaster.forecast and top-level forecast
    int_csv = _write(tmp_path / "int.csv", "unique_id,ds,y\n001,1,5\n001,2,6\n001,3,7\n001,4,8\n001,5,9\nNA,1,7\nNA,2,7\nNA,3,7\nNA,4,7\nNA,5,7\n")
    out = batchforecast.forecast(int_csv, h=1, freq="1")
    assert out["unique_id"].tolist() == ["001", "NA"]
    assert str(out["ds"].dtype) == "int64"
    assert out["forecast"].tolist() == [9.0, 7.0]

    # Full daily sales pipeline directly from CSV path
    sales = _daily_csv(tmp_path)
    fc_sales = Forecaster(
        models={"last": Naive(), "week": SeasonalNaive(7), "avg14": WindowAverage(14)},
        freq="D",
    )
    sel = fc_sales.select(
        sales, h=7, windows=4, step=7,
        score_unit="window_total",
        expected_ids=["S01", "S02"],
        expected_cutoff=pd.Timestamp("2026-12-27"),
    )
    assert sel.status == "ok"
    assert len(sel.summary) == 2


def test_direct_csv_preserves_isolation_and_roster_contracts(tmp_path):
    csv_path = _write(
        tmp_path / "panel.csv",
        "\n".join([
            "unique_id,ds,y",
            "S01,2026-11-01,1", "S01,2026-11-03,3", "S01,2026-11-04,4",
            "S02,2026-11-01,1", "S02,2026-11-01,2", "S02,2026-11-02,3",
            "S03,2026-11-01,1", "S03,2026-11-02,2", "S03,2026-11-03,3", "S03,2026-11-04,4",
        ]) + "\n",
    )
    fc = Forecaster(models={"last": Naive()}, freq="D")

    with pytest.raises(ForecastError) as roster_exc:
        fc.select(csv_path, h=1, windows=1, expected_ids=["S01", "S02", "S03", "S04"], errors="isolate")
    assert roster_exc.value.code == "roster_mismatch"
    assert roster_exc.value.context == {"missing": ["S04"], "extra": []}

    part = fc.select(csv_path, h=1, windows=1, expected_ids=["S01", "S02", "S03"], errors="isolate")
    assert part.status == "partial"
    assert [f.entity_id for f in part.failures] == ["S01", "S02"]
    assert [f.code for f in part.failures] == ["missing_time", "duplicate_time"]
    assert part.forecast["unique_id"].tolist() == ["S03"]


def test_direct_csv_file_and_encoding_errors_hide_private_paths(tmp_path):
    secret_dir = tmp_path / "private-secret-folder"
    secret_dir.mkdir()
    fc = Forecaster(models={"last": Naive()}, freq="D")

    missing = secret_dir / "absent.csv"
    with pytest.raises(ForecastError) as exc:
        fc.forecast(missing, h=1)
    assert exc.value.code == "file_not_found"
    assert exc.value.context == {"file": "absent.csv"}
    assert "private-secret-folder" not in str(exc.value)
    assert isinstance(exc.value.__cause__, FileNotFoundError)

    with pytest.raises(ForecastError) as exc:
        fc.forecast(secret_dir, h=1)
    assert exc.value.code == "invalid_path"
    assert str(tmp_path) not in str(exc.value)
    expected_dir_cause = (IsADirectoryError, PermissionError) if os.name == "nt" else IsADirectoryError
    assert isinstance(exc.value.__cause__, expected_dir_cause)

    bad_utf8 = secret_dir / "latin1.csv"
    bad_utf8.write_bytes(b"unique_id,ds,y\nS\xff,2026-11-01,1\n")
    with pytest.raises(ForecastError) as exc:
        fc.forecast(bad_utf8, h=1)
    assert exc.value.code == "encoding_error"
    assert exc.value.context["file"] == "latin1.csv"
    assert "private-secret-folder" not in str(exc.value)
    assert isinstance(exc.value.__cause__, UnicodeDecodeError)

    for bad_path in (b"sales.csv", "", "   ", "a\x00b.csv"):
        with pytest.raises(ForecastError) as exc:
            fc.forecast(bad_path, h=1)
        assert exc.value.code == "invalid_option"
        assert exc.value.context == {"parameter": "path"}

    with pytest.raises(ForecastError) as exc:
        fc.forecast(123, h=1)
    assert exc.value.code == "invalid_data"
    assert exc.value.context == {"field": "data"}

    if os.name != "nt" and hasattr(os, "geteuid") and os.geteuid() != 0:
        locked = secret_dir / "locked.csv"
        locked.write_text("unique_id,ds,y\nA,2026-11-01,1\n", encoding="utf-8")
        locked.chmod(0o000)
        try:
            with pytest.raises(ForecastError) as exc:
                fc.forecast(locked, h=1)
            assert exc.value.code == "permission_denied"
            assert "private-secret-folder" not in str(exc.value)
            assert isinstance(exc.value.__cause__, PermissionError)
        finally:
            locked.chmod(0o600)


def test_read_csv_permission_error_classification_cross_platform(tmp_path, monkeypatch):
    secret_parent = tmp_path / "private-secret-folder"
    secret_dir = secret_parent / "sales_dir"
    secret_dir.mkdir(parents=True)
    locked = secret_parent / "locked.csv"
    _write(locked, "unique_id,ds,y\nA,2026-11-01,1\n")
    fc = Forecaster(models={"last": Naive()}, freq="D")

    dir_exc = PermissionError(errno.EACCES, "Permission denied", str(secret_dir))

    def fail_dir_open(*args, **kwargs):
        raise dir_exc

    monkeypatch.setattr(csv_mod, "open", fail_dir_open, raising=False)
    with pytest.raises(ForecastError) as exc:
        fc.forecast(secret_dir, h=1)
    assert exc.value.code == "invalid_path"
    assert exc.value.stage == "input"
    assert exc.value.context == {"file": "sales_dir"}
    assert "private-secret-folder" not in str(exc.value)
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__cause__ is dir_exc

    file_exc = PermissionError(errno.EACCES, "Permission denied", str(locked))

    def fail_file_open(*args, **kwargs):
        raise file_exc

    monkeypatch.setattr(csv_mod, "open", fail_file_open, raising=False)
    with pytest.raises(ForecastError) as exc:
        fc.forecast(locked, h=1)
    assert exc.value.code == "permission_denied"
    assert exc.value.stage == "input"
    assert exc.value.context == {"file": "locked.csv"}
    assert "private-secret-folder" not in str(exc.value)
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__cause__ is file_exc


@pytest.mark.parametrize("probe_exc_cls", [PermissionError, OSError])
def test_read_csv_permission_error_probe_failure_does_not_mask_cause(
    tmp_path, monkeypatch, probe_exc_cls
):
    secret_parent = tmp_path / "private-secret-folder"
    secret_parent.mkdir()
    target = secret_parent / "unstat.csv"
    fc = Forecaster(models={"last": Naive()}, freq="D")

    open_exc = PermissionError(errno.EACCES, "Permission denied", str(target))
    probe_exc = probe_exc_cls(errno.EACCES, "stat failed", str(target))

    def fail_open(*args, **kwargs):
        raise open_exc

    def fail_is_dir(self):
        raise probe_exc

    monkeypatch.setattr(csv_mod, "open", fail_open, raising=False)
    monkeypatch.setattr(Path, "is_dir", fail_is_dir)
    with pytest.raises(ForecastError) as exc:
        fc.forecast(target, h=1)
    assert exc.value.code == "permission_denied"
    assert exc.value.stage == "input"
    assert exc.value.context == {"file": "unstat.csv"}
    assert "private-secret-folder" not in str(exc.value)
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__cause__ is open_exc
    assert exc.value.__cause__ is not probe_exc


def test_read_csv_chinese_path_crlf_bom_and_directory_error(tmp_path, monkeypatch):
    cn_parent = tmp_path / "\u79c1\u5bc6\u76ee\u5f55"
    cn_dir = cn_parent / "\u5bfc\u51fa\u6587\u4ef6\u5939"
    cn_dir.mkdir(parents=True)
    cn_csv = cn_parent / "\u9500\u552e\u6570\u636e.csv"
    _write(
        cn_csv,
        "\ufeffunique_id,ds,y\r\n"
        "\u534e\u4e1c01,2026-11-01,10\r\n"
        "\u534e\u4e1c01,2026-11-02,12.5\r\n",
    )
    fc = Forecaster(models={"last": Naive()}, freq="D")

    pred = fc.forecast(cn_csv, h=1)
    assert pred.candidates["unique_id"].tolist() == ["\u534e\u4e1c01"]
    assert pred.candidates["forecast"].tolist() == [12.5]

    with pytest.raises(ForecastError) as exc:
        fc.forecast(cn_dir, h=1)
    assert exc.value.code == "invalid_path"
    assert exc.value.context == {"file": "\u5bfc\u51fa\u6587\u4ef6\u5939"}
    assert "\u79c1\u5bc6\u76ee\u5f55" not in str(exc.value)
    assert str(tmp_path) not in str(exc.value)
    expected_dir_cause = (IsADirectoryError, PermissionError) if os.name == "nt" else IsADirectoryError
    assert isinstance(exc.value.__cause__, expected_dir_cause)

    dir_exc = PermissionError(errno.EACCES, "Permission denied", str(cn_dir))

    def fail_cn_dir_open(*args, **kwargs):
        raise dir_exc

    monkeypatch.setattr(csv_mod, "open", fail_cn_dir_open, raising=False)
    with pytest.raises(ForecastError) as exc:
        fc.forecast(cn_dir, h=1)
    assert exc.value.code == "invalid_path"
    assert exc.value.context == {"file": "\u5bfc\u51fa\u6587\u4ef6\u5939"}
    assert "\u79c1\u5bc6\u76ee\u5f55" not in str(exc.value)
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__cause__ is dir_exc

    file_exc = PermissionError(errno.EACCES, "Permission denied", str(cn_csv))

    def fail_cn_file_open(*args, **kwargs):
        raise file_exc

    monkeypatch.setattr(csv_mod, "open", fail_cn_file_open, raising=False)
    with pytest.raises(ForecastError) as exc:
        fc.forecast(cn_csv, h=1)
    assert exc.value.code == "permission_denied"
    assert exc.value.context == {"file": "\u9500\u552e\u6570\u636e.csv"}
    assert "\u79c1\u5bc6\u76ee\u5f55" not in str(exc.value)
    assert str(tmp_path) not in str(exc.value)
    assert exc.value.__cause__ is file_exc


@pytest.mark.parametrize(
    "freq,content,expected_field,expected_record,forbidden_snippet",
    [
        ("D", "", "df", None, None),
        ("D", "\ufeff", "df", None, None),
        ("D", "unique_id,ds,y\n", "df", None, None),
        ("D", "unique_id,ds,y,extra\nA,2026-11-01,1,2\n", "header", 1, None),
        ("D", "unique_id, ds,y\nA,2026-11-01,1\n", "header", 1, None),
        ("D", "unique_id,ds,ds\nA,2026-11-01,1\n", "header", 1, None),
        ("D", "unique_id,ds,y\n\nA,2026-11-01,1\n", "csv", 2, None),
        ("D", "unique_id,ds,y\nA,2026-11-01,1,EXTRA_SECRET\n", "csv", 2, "EXTRA_SECRET"),
        ("D", "unique_id,ds,y\nA,2026-11-01\n", "csv", 2, None),
        ("D", 'unique_id,ds,y\n"unclosed_SECRET,2026-11-01,1\n', "csv", 2, "unclosed_SECRET"),
        ("D", "unique_id,ds,y\n,2026-11-01,1\n", "unique_id", 2, None),
        ("1", "unique_id,ds,y\nA,2026-11-01,1\n", "ds", 2, None),
        ("1", "unique_id,ds,y\nA,1.0,1\n", "ds", 2, None),
        ("1", "unique_id,ds,y\nA,1_0,1\n", "ds", 2, None),
        ("1", "unique_id,ds,y\nA,9223372036854775808,1\n", "ds", 2, None),
        ("D", "unique_id,ds,y\nA,1,1\n", "ds", 2, None),
        ("D", "unique_id,ds,y\nA,2026-11-01Z,1\n", "ds", 2, None),
        ("D", "unique_id,ds,y\nA,2026-11-01T00:00:00+00:00,1\n", "ds", 2, None),
        ("D", "unique_id,ds,y\nA,2026-02-29,1\n", "ds", 2, None),
        ("D", "unique_id,ds,y\nA,2026-11-01T00:00:00.000000001,1\n", "ds", 2, None),
        ("D", "unique_id,ds,y\nA,SECRET_BAD_DATE,1\n", "ds", 2, "SECRET_BAD_DATE"),
        ("D", "unique_id,ds,y\nA,2026-11-01,\n", "y", 2, None),
        ("D", "unique_id,ds,y\nA,2026-11-01,NaN\n", "y", 2, None),
        ("D", "unique_id,ds,y\nA,2026-11-01,inf\n", "y", 2, None),
        ("D", "unique_id,ds,y\nA,2026-11-01,SECRET_VAL\n", "y", 2, "SECRET_VAL"),
        ("D", "unique_id,ds,y\nA,2026-11-01,9007199254740993\n", "y", 2, None),
        ("D", "unique_id,ds,y\nA,2026-11-01,9007199254740993.0\n", "y", 2, None),
        ("D", "unique_id,ds,y\nA,2026-11-01,9.007199254740993e15\n", "y", 2, None),
        ("D", "unique_id,ds,y\nA,2026-11-01,1e309\n", "y", 2, None),
        ("D", "unique_id,ds,y\nA,2026-11-01,1e-400\n", "y", 2, None),
    ],
)
def test_read_csv_rejects_bad_rows_without_echoing_row(
    tmp_path, freq, content, expected_field, expected_record, forbidden_snippet
):
    path = _write(tmp_path / "bad.csv", content)
    fc = Forecaster(models={"last": Naive()}, freq=freq)
    with pytest.raises(ForecastError) as exc:
        fc.forecast(path, h=1)
    assert exc.value.code == "invalid_data"
    assert exc.value.stage == "input"
    assert exc.value.context["field"] == expected_field
    if expected_record is not None:
        assert exc.value.context["record"] == expected_record
    if forbidden_snippet is not None:
        assert forbidden_snippet not in str(exc.value)
        assert forbidden_snippet not in repr(exc.value.context)


def test_friendly_errors_no_global_hook_and_does_not_swallow_other_exceptions():
    hook_before = sys.excepthook
    with friendly_errors():
        assert sys.excepthook is hook_before
    assert sys.excepthook is hook_before

    for err in (KeyError("boom"), ValueError("plain"), FileNotFoundError("raw"), pd.errors.ParserError("bad")):
        with pytest.raises(type(err)):
            with friendly_errors():
                raise err

    df = _int_df()
    roster = [f"STORE_{i:04d}" for i in range(500)]
    with pytest.raises(ForecastError) as exc:
        Forecaster(models={"last": Naive()}, freq=1).select(df, h=1, windows=1, expected_ids=roster)
    assert exc.value.code == "roster_mismatch"
    assert len(exc.value.context["missing"]) == 500
    assert exc.value.context["extra"] == ["A", "B"]


def _run_subprocess(code: str) -> subprocess.CompletedProcess[str]:
    if sys.flags.isolated:
        return subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    src_paths = [str(Path(batchforecast.__file__).resolve().parents[1])]
    for mod_name in ("batchforecast_series_plan", "batchforecast_baselines", "batchforecast_calibration", "batchforecast_eval"):
        mod = sys.modules[mod_name]
        src_paths.append(str(Path(mod.__file__).resolve().parents[1]))
    if existing:
        src_paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(src_paths))
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


def test_friendly_errors_subprocess_no_traceback_and_compact_roster(tmp_path):
    sales = _daily_csv(tmp_path)
    secret_missing = tmp_path / "secret-dir-xyz" / "nope.csv"

    proc = _run_subprocess(f"""
from batchforecast.models import Naive
from batchforecast.pro import Forecaster, friendly_errors
with friendly_errors():
    fc = Forecaster(models={{"last": Naive()}}, freq=1)
    fc.select({str(sales)!r}, h=7, windows=2)
""")
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "freq='D'" in proc.stderr
    assert len(proc.stderr.strip().splitlines()) == 1

    proc = _run_subprocess(f"""
from batchforecast import forecast
from batchforecast.pro import friendly_errors
with friendly_errors():
    forecast({str(secret_missing)!r}, h=7)
""")
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "secret-dir-xyz" not in proc.stderr
    assert "nope.csv" in proc.stderr
    assert len(proc.stderr.strip().splitlines()) == 1

    proc = _run_subprocess(f"""
from batchforecast.models import Naive
from batchforecast.pro import Forecaster, friendly_errors
with friendly_errors():
    fc = Forecaster(models={{"last": Naive()}}, freq="D")
    fc.select({str(sales)!r}, h=7, windows=2, expected_ids=[f"STORE_{{i:04d}}" for i in range(500)])
""")
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "(+495 more)" in proc.stderr
    assert len(proc.stderr) < 500
    assert len(proc.stderr.strip().splitlines()) == 1

    proc = _run_subprocess("""
from batchforecast.pro import friendly_errors
with friendly_errors():
    raise KeyError("unexpected fault")
""")
    assert proc.returncode != 0
    assert "Traceback" in proc.stderr
    assert "KeyError: 'unexpected fault'" in proc.stderr


def test_bad_home_is_actionable(monkeypatch):
    def fail(_):
        raise RuntimeError("no home")
    monkeypatch.setattr(Path, "expanduser", fail)
    fc = Forecaster(models={"last": Naive()}, freq="D")
    with pytest.raises(ForecastError, match="absolute path") as err:
        fc.forecast("~/sales.csv", h=1)
    assert err.value.code == "invalid_path"
