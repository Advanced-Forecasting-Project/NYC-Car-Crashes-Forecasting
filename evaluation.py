"""
Shared evaluation set-up for the NYC crash forecasting project.

Every individual notebook (MSTL, AutoARIMA, AutoETS) uses this file, so that all
models are trained on the same data and scored on the same forecast origins,
horizons and metrics. The settings are explained in the Problem Definition notebook.

    from evaluation import load_daily, cv_config, evaluate, evaluate_by_horizon

    df = load_daily()                                    # post-COVID daily series
    df_cv, cv_kwargs = cv_config(df, "validation")
    cv_df = StatsForecast(models=[...], freq="D").cross_validation(df=df_cv, **cv_kwargs)
    evaluate(cv_df, df)
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Agreed settings
# ---------------------------------------------------------------------------
DATA_URL = ("https://raw.githubusercontent.com/Advanced-Forecasting-Project/"
            "NYC-Car-Crashes-Forecasting/refs/heads/main/data/nyc_daily_crash_counts.csv")

FREQ = "D"
SEASON_LENGTH = 7          # weekly pattern in daily data
HORIZON = 28               # every forecast covers the next 28 days
STEP_SIZE = 29             # a new forecast origin every 29 days (4 weeks + 1 day)

TRAIN_START = pd.Timestamp("2020-07-01")    # first day used for training (post-COVID)
VALID_START, VALID_END = pd.Timestamp("2022-07-07"), pd.Timestamp("2023-01-24")
TEST_START, TEST_END = pd.Timestamp("2023-01-25"), pd.Timestamp("2023-08-14")
PERIODS = {"validation": (VALID_START, VALID_END), "test": (TEST_START, TEST_END)}

# Forecast steps reported separately: the 7-day and the 28-day horizon
HORIZON_BUCKETS = {"h 1-7": (1, 7), "h 8-28": (8, 28), "h 1-28": (1, 28)}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_daily(start=TRAIN_START, url=DATA_URL):
    """Cleaned daily crash counts in statsforecast format (unique_id, ds, y).

    By default the series starts on TRAIN_START. Use start=None for the full history.
    """
    raw = pd.read_csv(url, parse_dates=["date"])
    df = pd.DataFrame({"unique_id": "nyc_crashes", "ds": raw["date"],
                       "y": raw["crash_count"].astype(float)})
    if start is not None:
        df = df[df["ds"] >= pd.Timestamp(start)]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Rolling-origin cross-validation
# ---------------------------------------------------------------------------
def get_cutoffs(period, h=HORIZON, step_size=STEP_SIZE):
    """Forecast origins (last day of training data) for 'validation' or 'test'.

    Placed backwards from the period end, the same way StatsForecast.cross_validation does.
    """
    start, end = PERIODS[period]
    n_windows = ((end - start).days + 1 - h) // step_size + 1
    last = end - pd.Timedelta(h, unit="D")
    return [last - pd.Timedelta(k * step_size, unit="D") for k in range(n_windows)][::-1]


def cv_config(df, period, h=HORIZON, step_size=STEP_SIZE):
    """Data and arguments for StatsForecast.cross_validation.

    The series is cut at the end of the period, so nothing after it can be seen.
    """
    end = PERIODS[period][1]
    n_windows = len(get_cutoffs(period, h, step_size))
    return df[df["ds"] <= end].copy(), {"h": h, "step_size": step_size, "n_windows": n_windows}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def mae(y, y_hat):
    return np.mean(np.abs(y - y_hat))


def rmse(y, y_hat):
    return np.sqrt(np.mean((y - y_hat) ** 2))


def mape(y, y_hat):
    return np.mean(np.abs((y - y_hat) / y)) * 100       # the series has no zero days


def bias(y, y_hat):
    return np.mean(y - y_hat)                            # > 0 means under-forecasting


def mase_scale(train_y, season_length=SEASON_LENGTH):
    """In-sample MAE of the seasonal naive forecast on the training data."""
    train_y = np.asarray(train_y, dtype=float)
    return np.mean(np.abs(train_y[season_length:] - train_y[:-season_length]))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def model_columns(cv_df):
    return [c for c in cv_df.columns if c not in ["unique_id", "ds", "cutoff", "y", "h"]]


def add_horizon(cv_df):
    """Add the forecast step h: 1 = the day after the origin, 28 = the last day."""
    out = cv_df.copy()
    out["h"] = (out["ds"] - out["cutoff"]).dt.days
    return out


def evaluate(cv_df, df, per_origin=False):
    """Score cross-validation forecasts with the agreed metrics.

    cv_df : output of StatsForecast.cross_validation (one column per model)
    df    : the series the models were trained on (used for the MASE scale,
            with data up to each origin only)

    Each metric is calculated per origin and horizon group, then averaged over
    the origins. MAE_sd is the standard deviation of MAE across origins (stability).
    """
    cv_df = add_horizon(cv_df)
    rows = []
    for cutoff, window in cv_df.groupby("cutoff"):
        scale = mase_scale(df.loc[df["ds"] <= cutoff, "y"])
        for label, (first, last) in HORIZON_BUCKETS.items():
            part = window[window["h"].between(first, last)]
            y = part["y"].to_numpy()
            for model in model_columns(cv_df):
                y_hat = part[model].to_numpy()
                rows.append({"model": model, "horizon": label, "cutoff": cutoff,
                             "MAE": mae(y, y_hat), "RMSE": rmse(y, y_hat),
                             "MAPE": mape(y, y_hat), "MASE": mae(y, y_hat) / scale,
                             "Bias": bias(y, y_hat)})
    scores = pd.DataFrame(rows)
    if per_origin:
        return scores
    return scores.groupby(["model", "horizon"], sort=False).agg(
        MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), MAPE=("MAPE", "mean"),
        MASE=("MASE", "mean"), Bias=("Bias", "mean"), MAE_sd=("MAE", "std"),
        origins=("MAE", "size"))


def evaluate_by_horizon(cv_df):
    """MAE for each forecast step h = 1..28 (rows) and model (columns)."""
    cv_df = add_horizon(cv_df)
    return pd.DataFrame({m: cv_df.groupby("h")[["y", m]].apply(lambda g, m=m: mae(g["y"], g[m]))
                         for m in model_columns(cv_df)})
