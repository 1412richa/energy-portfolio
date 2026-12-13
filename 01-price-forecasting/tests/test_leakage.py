import numpy as np
import pandas as pd

from price_forecasting.columns import TARGET
from price_forecasting.features.price_features import add_price_features

# Delivery day D is the March clock change, so the skipped hour is covered too
D = pd.Timestamp("2024-03-31")


def make_prices():
    """About 60 days of made-up hourly prices, built in Berlin time and stored in UTC."""
    idx = pd.date_range("2024-02-15", "2024-04-15", freq="h", inclusive="left",
                        tz="Europe/Berlin").tz_convert("UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame({TARGET: rng.normal(80, 20, len(idx))}, index=idx)


def berlin_date(index):
    return index.tz_convert("Europe/Berlin").tz_localize(None).normalize()


# Test that changing prices from day D onwards cannot change the features of day D or earlier
def test_price_features_do_not_use_prices_from_the_same_day_or_later():
    df = make_prices()
    day = berlin_date(df.index)

    shocked = df.copy()
    shocked.loc[day >= D, TARGET] += 1000

    normal = add_price_features(df).drop(columns=TARGET)
    changed = add_price_features(shocked).drop(columns=TARGET)

    # Features up to and including D must be identical
    known = day <= D
    pd.testing.assert_frame_equal(normal[known], changed[known])

    # On D+1 the features must react, or the test above would pass for features that ignore prices
    next_day = day == D + pd.Timedelta(days=1)
    assert (changed.loc[next_day, "price_lag_d1"] != normal.loc[next_day, "price_lag_d1"]).all()
