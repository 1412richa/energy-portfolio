"""Price features: same-hour lags, D-1 daily statistics and rolling averages."""
import pandas as pd

from price_forecasting.columns import TARGET as P
from price_forecasting.timeutils import same_hour_lag


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df (hourly, UTC index) with the price features added."""
    df = df.copy()
    wall = df.index.tz_convert("Europe/Berlin").tz_localize(None)   # German wall-clock time
    date = wall.normalize()                                          # German delivery date

    # Price lags at the same German wall-clock hour
    for k in [1, 2, 3, 7]:
        df[f"price_lag_d{k}"] = same_hour_lag(df[P], days=k)

    # Mean, min and max of the previous delivery day
    daily = df[P].groupby(date).agg(["mean", "min", "max"])
    prev_day = date - pd.Timedelta(days=1)
    for stat in ["mean", "min", "max"]:
        df[f"price_d1_{stat}"] = daily[stat].reindex(prev_day).to_numpy()

    # Rolling averages of daily mean prices, ending on D-1
    daily_mean = daily["mean"].asfreq("D")
    for window in [7, 30]:
        rolled = daily_mean.rolling(window, min_periods=int(window * 0.8)).mean()
        df[f"price_roll{window}d"] = rolled.reindex(prev_day).to_numpy()

    return df