import numpy as np
import pandas as pd
import pytest
from price_forecasting.models.evaluation import metrics, lago_naive, sign_skill, split, negative_price_table, evaluate
from price_forecasting.columns import TARGET

# Test that bias is calculated as forecast minus actual
def test_bias_is_forecast_minus_actual():
    y = pd.Series([10.0, 20.0])
    pred = pd.Series([12.0, 17.0])
    m = metrics(y, pred)
    assert m["MAE"] == pytest.approx(2.5)
    assert m["bias"] == pytest.approx(-0.5)        # positive = over-forecasting

# Test that metrics skips hours with missing forecasts
def test_metrics_skip_missing_forecasts():
    m = metrics(pd.Series([10.0, 20.0]), pd.Series([12.0, np.nan]))
    assert m["hours"] == 1
    assert m["MAE"] == pytest.approx(2.0)

# Test that rMAE is calculated correctly, and naive scored against itself returns 1.0
def test_rmae_is_model_mae_over_naive_mae():
    y = pd.Series([10.0, 20.0])
    pred = pd.Series([11.0, 19.0])      # MAE 1
    naive = pd.Series([12.0, 18.0])     # MAE 2
    assert metrics(y, pred, naive)["rMAE"] == pytest.approx(0.5)
    assert metrics(y, naive, naive)["rMAE"] == pytest.approx(1.0)

# Test that sign_skill returns NaN for recall and precision when there are no negative hours
def test_sign_skill_recall_and_precision():
    s = sign_skill(pd.Series([-5.0, -3.0, -1.0, 4.0, 6.0]),
                   pd.Series([-2.0, 1.0, 1.0, -1.0, 5.0]))
    t = sign_skill(pd.Series([5.0, 3.0]),
                    pd.Series([1.0, 2.0]))
    assert s["neg_recall"] == pytest.approx(1 / 3)
    assert s["neg_precision"] == pytest.approx(1 / 2)
    assert np.isnan(t["neg_recall"])
    assert np.isnan(t["neg_precision"])

# Test that lago_naive uses the last week's price for Monday, Saturday, and Sunday    
def test_lago_naive_uses_last_week_on_mon_sat_sun():
    idx = pd.date_range("2024-06-03", periods=7, freq="D", tz="Europe/Berlin").tz_convert("UTC")
    df = pd.DataFrame({"price_lag_d1": 1.0, "price_lag_d7": 7.0}, index=idx)   # 3 June 2024 = Monday
    assert lago_naive(df).tolist() == [7, 1, 1, 1, 1, 7, 7]

# Test that split follows year boundaries as per Berlin time
def test_split_follows_berlin_year_boundaries():
    idx = pd.DatetimeIndex([
        "2023-12-31 23:00", "2024-01-01 00:00",
        "2024-12-31 23:00", "2025-01-01 00:00",
    ], tz="Europe/Berlin").tz_convert("UTC")
    train, val, test = split(pd.DataFrame({TARGET: [1, 2, 3, 4]}, index=idx))
    assert train[TARGET].tolist() == [1]
    assert val[TARGET].tolist() == [2, 3]
    assert test[TARGET].tolist() == [4]

# Test that both columns in negative_price_table add up to the same number of negative hours, and that missing forecasts are counted
def test_negative_price_table_counts_negatives_and_missing():
    idx = pd.date_range("2024-06-01", periods=5, freq="D", tz="Europe/Berlin").tz_convert("UTC")
    df = pd.DataFrame({TARGET: [-10, -30, 5, -60, 0]}, index=idx)
    y_pred = pd.Series([-15, -25, 10, np.nan, 5], index=idx)
    table = negative_price_table(df, y_pred, "model")
    assert table["actual"].sum() == 3
    assert table["model"].sum() == 3                # 2 forecasts + 1 missing
    assert table.loc["missing", "model"] == 1

# Test that evaluate works when low_resid_flag is stored as 0/1 instead of boolean
def test_evaluate_handles_low_resid_flag_as_int():
    idx = pd.date_range("2024-06-01", periods=5, freq="D", tz="Europe/Berlin").tz_convert("UTC")
    df = pd.DataFrame({TARGET: [10.0, 20, 30, 40, 50], "low_resid_flag": [0, 1, 0, 1, 0],
                       "price_lag_d1": 15.0, "price_lag_d7": 15.0}, index=idx)
    y_pred = pd.Series([12.0, 18, 29, 41, 49], index=idx)
    result = evaluate(df, y_pred, "model").set_index("subset")
    assert result.loc["low_resid_load", "hours"] == 2
    assert result.loc["low_resid_load", "MAE"] == pytest.approx(1.5)