import numpy as np
import pandas as pd
import pytest
from price_forecasting.timeutils import long_gap_mask, same_hour_lag, known_by_noon_d1

# Test that a gap of 3 hours is not considered long
def test_three_hour_gap_is_not_long():
    s = pd.Series([1, np.nan, np.nan, np.nan, 5])
    assert not long_gap_mask(s).any()

# Test that all four hours of a 4-hour gap, and only those, are marked
def test_four_hour_gap_is_long():
    s = pd.Series([1, np.nan, np.nan, np.nan, np.nan, 6])
    assert long_gap_mask(s).tolist() == [False, True, True, True, True, False]

# Test that day D uses the last price dated D-2 or earlier (Monday and Tuesday use Friday's)
def test_fuel_price_uses_last_value_from_d_minus_2_or_earlier():
    s = pd.Series([10.0, 11.0, 20.0],
                  index=pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08"]))
    result = known_by_noon_d1(s, pd.date_range("2024-01-08", "2024-01-10", freq="D"))
    assert result["value"].tolist() == [11, 11, 20]
    assert result["age_d"].tolist() == [3, 4, 2]

# Test that the D-1 lag is right on the day after each clock change
@pytest.mark.parametrize("start, end, hour, expected", [
    ("2024-03-29 23:00", "2024-04-01 21:00", "2024-04-01 02:00", 25.5),
    ("2024-10-25 22:00", "2024-10-28 22:00", "2024-10-28 02:00", 26.5),
], ids=["skipped_march_hour", "repeated_october_hour"])
def test_same_hour_lag_across_clock_change(start, end, hour, expected):
    idx = pd.date_range(start, end, freq="h", tz="UTC")
    price = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    lag = same_hour_lag(price, days=1)
    assert lag[pd.Timestamp(hour, tz="Europe/Berlin")] == pytest.approx(expected)

# Test that 'days' is used: a 7-day lag is 168 hours back when there is no clock change
def test_same_hour_lag_uses_days():
    idx = pd.date_range("2024-06-01", periods=240, freq="h", tz="UTC")
    price = pd.Series(np.arange(240.0), index=idx)
    assert same_hour_lag(price, days=7).iloc[-1] == 71      # 239 - 168