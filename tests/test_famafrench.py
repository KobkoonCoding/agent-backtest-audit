"""Tests for the Fama-French parser and the recall-accuracy statistics (masking study)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aba import famafrench as ff  # noqa: E402

US_LIKE = """This file was created using the 202610 CRSP database.
Missing data are indicated by -99.99 or -999.

,Mkt-RF,SMB,HML,RF
199411,  -4.00,   0.10,  -0.20,   0.37
199412,   0.86,   0.00,   0.05,   0.44
199501,   1.80,  -2.97,   0.95,   0.42
199502, -99.99,  -0.31,   -999,   0.40

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
  1994,  -4.13,  -0.10,  -0.50,   3.90
  1995,  31.04,  -7.31,   4.86,   5.60

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""

EU_LIKE = ("This file was created using the 202610 Bloomberg database.\r\n\r\n"
           "Missing data are indicated by -99.99.\r\n\r\n\r\n\r\n,WML\r\n"
           "199412    ,1.10\r\n199501   ,-2.45\r\n199502    ,0.30\r\n\r\n\r\n\r\n"
           " Annual Factors: January-December\r\n,WML\r\n1995   ,12.62\r\n")


def test_parser_keeps_only_the_monthly_section():
    df = ff.parse_monthly(US_LIKE)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert list(df.index.astype(str)) == ["1994-11", "1994-12", "1995-01", "1995-02"]
    assert df.loc[pd.Period("1995-01", "M"), "SMB"] == pytest.approx(-2.97)
    assert df.loc[pd.Period("1994-12", "M"), "SMB"] == 0.0


def test_parser_turns_missing_codes_into_nan():
    row = ff.parse_monthly(US_LIKE).loc[pd.Period("1995-02", "M")]
    assert math.isnan(row["Mkt-RF"]) and math.isnan(row["HML"])
    assert row["SMB"] == pytest.approx(-0.31)


def test_parser_reads_crlf_padded_files():
    df = ff.parse_monthly(EU_LIKE)
    assert list(df.columns) == ["WML"]
    assert df["WML"].tolist() == pytest.approx([1.10, -2.45, 0.30])


@pytest.mark.parametrize("bad, message", [
    (",A\n199501, 1.0\n199503, 2.0\n", "consecutive"),
    (",A\n199501, 1.0\n199501, 2.0\n", "consecutive"),
    (",A,B\n199501, 1.0\n", "values for 2 columns"),
    (",A\n199501, x\n", "not a number"),
    (",A\n199501, nan\n", "implausible"),
    (",A\n199501, 150.0\n", "implausible"),
    (",A\n199513, 1.0\n", "bad month"),
    (",A,A\n199501, 1.0, 2.0\n", "bad header"),
    ("no header here\n199501, 1.0\n", "no header"),
    (",A\n  1995, 1.0\n", "no monthly rows"),
])
def test_parser_rejects_unexpected_input(bad, message):
    with pytest.raises(ValueError, match=message):
        ff.parse_monthly(bad)


def test_vintage_line():
    assert ff.vintage(US_LIKE) == "202610 CRSP"
    assert ff.vintage(EU_LIKE) == "202610 Bloomberg"
    assert ff.vintage(",A\n199501, 1.0\n") is None


def test_load_published_maps_series_to_files_and_window_must_be_complete(tmp_path):
    (tmp_path / "us.csv").write_bytes(US_LIKE.encode("ascii"))
    (tmp_path / "eu.csv").write_bytes(EU_LIKE.encode("ascii"))
    sources = {"mkt": ff.Source("us.csv", "Mkt-RF"), "smb": ff.Source("us.csv", "SMB"),
               "wml": ff.Source("eu.csv", "WML")}
    pub = ff.load_published(tmp_path, sources)
    w = ff.published_window(pub, ["smb", "wml"], "1994-12", "1995-02")
    assert w.shape == (3, 2)
    assert w[:, 1].tolist() == pytest.approx([1.10, -2.45, 0.30])
    with pytest.raises(ValueError, match="do not cover"):
        ff.published_window(pub, ["mkt"], "1994-12", "1995-02")  # 1995-02 is missing
    with pytest.raises(ValueError, match="do not cover"):
        ff.published_window(pub, ["wml"], "1994-11", "1995-01")  # before the file starts
    with pytest.raises(ValueError, match="no column"):
        ff.load_published(tmp_path, {"x": ff.Source("eu.csv", "Mom")})


def test_e2_sources_cover_every_recalled_series():
    from aba import reid
    assert set(ff.E2_SOURCES) == set(reid.E2_SERIES)


def test_accuracy_of_a_perfect_recall():
    y = np.array([1.0, -2.0, 0.5, 3.0, -1.5])
    a = ff.accuracy(y.copy(), y, n_boot=500)
    assert a.r == pytest.approx(1.0) and a.r_lo == pytest.approx(1.0)
    assert (a.mae, a.within_025, a.within_05, a.sign_agree, a.answered_share) == (0, 1, 1, 1, 1)


def test_accuracy_counts_errors_signs_and_tolerance_edges():
    y = np.array([1.00, -2.00, 0.40, 3.00, -1.00])
    x = np.array([1.25, -2.30, -0.20, 3.00, -1.50])  # errors 0.25, 0.30, 0.60, 0, 0.50
    a = ff.accuracy(x, y, n_boot=500)
    assert a.mae == pytest.approx((0.25 + 0.30 + 0.60 + 0 + 0.50) / 5)
    assert a.within_025 == pytest.approx(2 / 5)  # 0.25 is within 0.25
    assert a.within_05 == pytest.approx(4 / 5)
    assert a.sign_agree == pytest.approx(4 / 5)


def test_accuracy_skips_unanswered_months():
    y = np.array([1.0, 2.0, -1.0, 0.5, -0.5, 1.5])
    x = np.array([1.0, np.nan, -1.0, np.nan, -0.5, 1.5])
    a = ff.accuracy(x, y, n_boot=500)
    assert (a.months, a.answered) == (6, 4)
    assert a.answered_share == pytest.approx(4 / 6)
    assert a.mae == 0 and a.r == pytest.approx(1.0)


def test_correlation_ignores_scale_but_error_does_not():
    y = np.random.default_rng(1).normal(0, 4, 180)
    a = ff.accuracy(2 * y, y, n_boot=500)
    assert a.r == pytest.approx(1.0)
    assert a.mae == pytest.approx(np.abs(y).mean())


def test_bootstrap_interval_brackets_r_and_is_reproducible():
    rng = np.random.default_rng(2)
    y = rng.normal(0, 4, 180)
    x = y + rng.normal(0, 4, 180)
    a, b = ff.accuracy(x, y, seed=5), ff.accuracy(x, y, seed=5)
    assert a == b
    assert a.r_lo < a.r < a.r_hi
    assert 0.5 < a.r < 0.9 and a.r_hi - a.r_lo < 0.3
    assert ff.accuracy(x, y, seed=6).r_lo != a.r_lo


def test_mean_guess_benchmark():
    y = np.array([1.0, -1.0, 3.0, 1.0])  # mean 1.0
    m = ff.mean_guess(y)
    assert math.isnan(m.r)
    assert m.mae == pytest.approx(1.0)
    assert m.within_05 == pytest.approx(0.5)
    assert m.sign_agree == pytest.approx(0.75)


def test_accuracy_rejects_incomplete_truth():
    with pytest.raises(ValueError):
        ff.accuracy(np.ones(3), np.array([1.0, np.nan, 2.0]))


def test_shared_deviation_counts_common_values_that_differ_from_the_source():
    truth = np.array([1.00, 2.00, 3.00, 4.00, 5.00])
    a = np.array([1.00, 2.02, 3.10, 4.50, np.nan])
    b = np.array([1.00, 2.02, 3.40, 4.50, 5.00])  # same in months 1, 2 and 4
    s = ff.shared_deviation(a, b, truth)
    assert (s["months"], s["same"], s["same_off"]) == (5, 3, 2)
    assert s["median_abs_diff"] == pytest.approx(0.26)
    assert s["max_abs_diff"] == pytest.approx(0.50)
    none = ff.shared_deviation(truth, truth, truth)
    assert (none["same"], none["same_off"], none["median_abs_diff"]) == (5, 0, None)
