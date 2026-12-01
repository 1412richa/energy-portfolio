import pandas as pd


def long_gap_mask(s, max_len=3):
    """True for missing values that belong to a gap longer than max_len hours."""
    gap = s.isna()
    run_length = gap.groupby((~gap).cumsum()).transform("sum")
    return gap & (run_length > max_len)


def same_hour_lag(price, days):
    """Price at the same German wall-clock hour, 'days' days earlier (price has a UTC index)."""
    wall = price.index.tz_convert("Europe/Berlin").tz_localize(None)
    # The repeated October hour is averaged; the skipped March hour is the mean of its neighbours
    price_wall = price.groupby(wall).mean().asfreq("h").interpolate(limit=1, limit_area="inside")
    looked_up = price_wall.reindex(wall - pd.Timedelta(days=days))
    return pd.Series(looked_up.to_numpy(), index=price.index)


def known_by_noon_d1(s, days, lag_days=2):
    """For each delivery day D: the last value dated on or before D-lag_days, and its age in days."""
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    cutoff = days - pd.Timedelta(days=lag_days)
    value = s.asof(cutoff).to_numpy()
    price_date = pd.DatetimeIndex(pd.Series(s.index, index=s.index).asof(cutoff))
    return pd.DataFrame({"value": value, "age_d": (days - price_date).days}, index=days)